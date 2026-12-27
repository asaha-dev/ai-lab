"""Research Landscape application state (state/research-landscape/landscape.sqlite).

Publications and releases themselves live in the shared data products; this file
holds only what is specific to this application, keyed by their ids:

- which organisation's query returned which publication, and how far each
  (organisation, source) pair has been fetched, so the next run asks only for
  what is new;
- cached tags from this application's taxonomy, per tagger version;
- monitoring candidates with their review status and notes, and the ids already
  seen, so a weekly run surfaces only new items;
- snapshots of counts per run date (append-only, for trend views) and a derived
  table of dated events (rebuilt on every build, for timeline views).
"""

import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Self

from lab_publications import Publication, PublicationStore, Source
from lab_storage import LocalStorage, backup_sqlite

from research_landscape.tagging import PaperTags

APPLICATION = "research-landscape"
SCHEMA_VERSION = 4  # 2: snapshots and events; 3: publication relevance; 4: leads

_SCHEMA = """
CREATE TABLE IF NOT EXISTS publication_orgs (
    publication_id TEXT NOT NULL,
    org            TEXT NOT NULL,
    source         TEXT NOT NULL,   -- which source's query matched this org
    PRIMARY KEY (publication_id, org, source)
);
CREATE TABLE IF NOT EXISTS fetch_runs (
    org        TEXT NOT NULL,
    source     TEXT NOT NULL,
    fetched_to TEXT NOT NULL,       -- ISO date the last successful run covered up to
    PRIMARY KEY (org, source)
);
CREATE TABLE IF NOT EXISTS publication_tags (
    publication_id TEXT NOT NULL,
    tagger         TEXT NOT NULL,   -- Tagger.id, e.g. "embedding:bge-small@1-3f2a"
    tags           TEXT NOT NULL,   -- PaperTags as JSON
    PRIMARY KEY (publication_id, tagger)
);
CREATE TABLE IF NOT EXISTS monitor_candidates (
    item_id     TEXT PRIMARY KEY,   -- publication id or release id
    product     TEXT NOT NULL CHECK (product IN ('publications', 'technology-releases')),
    axis        TEXT NOT NULL,
    run_date    TEXT NOT NULL,
    reviewed    INTEGER NOT NULL DEFAULT 0,
    reviewed_at TEXT,
    note        TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS monitor_seen (
    item_id    TEXT PRIMARY KEY,
    first_seen TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    run_date TEXT NOT NULL,         -- ISO date of the run that measured it
    org      TEXT NOT NULL,         -- organisation id, or '*' for the whole landscape
    metric   TEXT NOT NULL,
    value    REAL NOT NULL,
    PRIMARY KEY (run_date, org, metric)
);
CREATE TABLE IF NOT EXISTS events (
    id        TEXT PRIMARY KEY,     -- '<kind>:<record id>'
    date      TEXT NOT NULL,        -- ISO date, first day of the stated period
    precision TEXT NOT NULL CHECK (precision IN ('year', 'month', 'day')),
    kind      TEXT NOT NULL,
    orgs      TEXT NOT NULL,        -- comma-separated organisation ids
    title     TEXT NOT NULL,
    source    TEXT NOT NULL,
    record    TEXT NOT NULL         -- where the record lives
);
CREATE INDEX IF NOT EXISTS idx_events_date ON events(date);
CREATE TABLE IF NOT EXISTS deal_leads (
    url        TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    published  TEXT NOT NULL,       -- ISO date from the feed, or ''
    source     TEXT NOT NULL,       -- feed label
    orgs       TEXT NOT NULL,       -- comma-separated organisation ids matched
    first_seen TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'sent', 'dismissed'))
);
CREATE TABLE IF NOT EXISTS publication_relevance (
    publication_id TEXT NOT NULL,
    version        TEXT NOT NULL,   -- rule version, e.g. "ai-relevance@1"
    label          TEXT NOT NULL CHECK (label IN ('ai', 'mention', 'not_ai', 'unknown')),
    basis          TEXT NOT NULL CHECK (basis IN ('title', 'abstract', 'body', 'none')),
    hits           INTEGER NOT NULL,
    PRIMARY KEY (publication_id, version)
);
CREATE INDEX IF NOT EXISTS idx_publication_orgs_org ON publication_orgs(org);
CREATE INDEX IF NOT EXISTS idx_candidates_axis ON monitor_candidates(axis);
"""


def window_start(
    fetched_to: date | None, default_start: date, overlap_days: int
) -> date:
    """Where the next fetch should begin.

    Indexes add papers late, so each run re-reads a short overlap; identifiers
    absorb the duplicates. Never start before the configured window.
    """
    if fetched_to is None:
        return default_start
    return max(default_start, fetched_to - timedelta(days=overlap_days))


@dataclass(frozen=True)
class Candidate:
    item_id: str
    product: str
    axis: str
    run_date: str
    reviewed: bool = False
    reviewed_at: str | None = None
    note: str = ""


def state_path(storage: LocalStorage | None = None) -> Path:
    return (storage or LocalStorage()).state(APPLICATION) / "landscape.sqlite"


class LandscapeState:
    def __init__(self, path: Path | str) -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        (version,) = self._conn.execute("PRAGMA user_version").fetchone()
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"landscape state v{version} is newer than this code")
        self._conn.executescript(_SCHEMA)
        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._conn:
            yield self._conn

    def backup(self, target: Path) -> Path:
        self._conn.commit()
        return backup_sqlite(Path(self.path), target)

    # --- organisations and incremental fetching --------------------------------------

    def link_orgs(
        self, org: str, source: Source, publication_ids: Iterable[str]
    ) -> None:
        with self._transaction() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO publication_orgs VALUES (?, ?, ?)",
                [(pid, org, source.value) for pid in publication_ids],
            )

    def orgs_of(self, publication_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT org FROM publication_orgs WHERE publication_id = ?",
            (publication_id,),
        )
        return {r["org"] for r in rows}

    def linked_publication_ids(self) -> set[str]:
        """Ids of papers linked to at least one organisation."""
        rows = self._conn.execute(
            "SELECT DISTINCT publication_id FROM publication_orgs"
        )
        return {r["publication_id"] for r in rows}

    def publication_ids(self, org: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT publication_id FROM publication_orgs WHERE org = ?", (org,)
        )
        return {r["publication_id"] for r in rows}

    def papers_for(
        self, publications: PublicationStore, org: str, start: date, end: date
    ) -> list[Publication]:
        """Publications linked to ``org`` and published in [start, end], newest first."""
        found = publications.get_many(self.publication_ids(org))
        selected = [
            p for p in found.values() if p.published and start <= p.published <= end
        ]
        by_id = sorted(selected, key=lambda p: p.id)
        return sorted(by_id, key=lambda p: p.published or date.min, reverse=True)

    def record_run(self, org: str, source: Source, fetched_to: date) -> None:
        """Mark (org, source) as fetched up to ``fetched_to``; call only on success."""
        with self._transaction() as conn:
            conn.execute(
                """INSERT INTO fetch_runs VALUES (?, ?, ?)
                   ON CONFLICT(org, source) DO UPDATE SET fetched_to=excluded.fetched_to""",
                (org, source.value, fetched_to.isoformat()),
            )

    def fetched_to(self, org: str, source: Source) -> date | None:
        row = self._conn.execute(
            "SELECT fetched_to FROM fetch_runs WHERE org = ? AND source = ?",
            (org, source.value),
        ).fetchone()
        return date.fromisoformat(row["fetched_to"]) if row else None

    # --- tag cache --------------------------------------------------------------------

    def put_tags(self, tags: Mapping[str, PaperTags]) -> None:
        """Cache tags by (publication id, tagger id); re-tagging overwrites."""
        with self._transaction() as conn:
            conn.executemany(
                """INSERT INTO publication_tags VALUES (?, ?, ?)
                   ON CONFLICT(publication_id, tagger) DO UPDATE SET tags=excluded.tags""",
                [(pid, t.tagger, t.model_dump_json()) for pid, t in tags.items()],
            )

    def get_tags(self, tagger_id: str, ids: Iterable[str]) -> dict[str, PaperTags]:
        wanted = list(ids)
        found: dict[str, PaperTags] = {}
        for i in range(0, len(wanted), 500):  # SQLite caps bound parameters
            chunk = wanted[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                "SELECT publication_id, tags FROM publication_tags "
                f"WHERE tagger = ? AND publication_id IN ({marks})",
                (tagger_id, *chunk),
            )
            for row in rows:
                found[row["publication_id"]] = PaperTags.model_validate_json(
                    row["tags"]
                )
        return found

    # --- monitoring -------------------------------------------------------------------

    def seen(self) -> set[str]:
        return {
            r["item_id"] for r in self._conn.execute("SELECT item_id FROM monitor_seen")
        }

    def mark_seen(self, item_ids: Iterable[str], now: datetime | None = None) -> None:
        stamp = (now or datetime.now(UTC)).isoformat()
        with self._transaction() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO monitor_seen VALUES (?, ?)",
                [(i, stamp) for i in item_ids],
            )

    def add_candidates(self, candidates: Sequence[Candidate]) -> int:
        """Insert new candidates; an existing id keeps its review history."""
        with self._transaction() as conn:
            before = conn.total_changes
            conn.executemany(
                """INSERT OR IGNORE INTO monitor_candidates
                   (item_id, product, axis, run_date, reviewed, reviewed_at, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        c.item_id,
                        c.product,
                        c.axis,
                        c.run_date,
                        int(c.reviewed),
                        c.reviewed_at,
                        c.note,
                    )
                    for c in candidates
                ],
            )
            return conn.total_changes - before

    def candidates(self) -> list[Candidate]:
        rows = self._conn.execute(
            "SELECT * FROM monitor_candidates ORDER BY run_date DESC, rowid"
        )
        return [
            Candidate(
                item_id=r["item_id"],
                product=r["product"],
                axis=r["axis"],
                run_date=r["run_date"],
                reviewed=bool(r["reviewed"]),
                reviewed_at=r["reviewed_at"],
                note=r["note"],
            )
            for r in rows
        ]

    def set_reviewed(
        self, item_id: str, reviewed: bool, now: datetime | None = None
    ) -> None:
        stamp = (now or datetime.now(UTC)).isoformat() if reviewed else None
        with self._transaction() as conn:
            conn.execute(
                "UPDATE monitor_candidates SET reviewed = ?, reviewed_at = ? "
                "WHERE item_id = ?",
                (int(reviewed), stamp, item_id),
            )

    def set_note(self, item_id: str, note: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE monitor_candidates SET note = ? WHERE item_id = ?",
                (note, item_id),
            )

    def put_snapshot(
        self, run_date: date, rows: Iterable[tuple[str, str, float]]
    ) -> None:
        """Record (org, metric, value) rows for a run; rerunning a day replaces it."""
        with self._transaction() as conn:
            conn.executemany(
                "INSERT INTO snapshots (run_date, org, metric, value) VALUES (?,?,?,?) "
                "ON CONFLICT (run_date, org, metric) DO UPDATE SET value = excluded.value",
                [(run_date.isoformat(), o, m, v) for o, m, v in rows],
            )

    def snapshots(self, org: str | None = None) -> list[tuple[str, str, str, float]]:
        """(run_date, org, metric, value) rows, oldest first."""
        query = "SELECT run_date, org, metric, value FROM snapshots"
        params: tuple[str, ...] = ()
        if org is not None:
            query, params = query + " WHERE org = ?", (org,)
        rows = self._conn.execute(query + " ORDER BY run_date, org, metric", params)
        return [(r[0], r[1], r[2], float(r[3])) for r in rows]

    def replace_events(self, rows: Sequence[tuple[str, ...]]) -> None:
        """Rebuild the derived events table in one transaction."""
        with self._transaction() as conn:
            conn.execute("DELETE FROM events")
            conn.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)", rows)

    def events(self, since: date | None = None) -> list[tuple[str, ...]]:
        query = "SELECT * FROM events"
        params: tuple[str, ...] = ()
        if since is not None:
            query, params = query + " WHERE date >= ?", (since.isoformat(),)
        rows = self._conn.execute(query + " ORDER BY date, id", params)
        return [tuple(r) for r in rows]

    def put_relevance(
        self, version: str, rows: Iterable[tuple[str, str, str, int]]
    ) -> None:
        """Store (publication_id, label, basis, hits) judged by rule ``version``."""
        with self._transaction() as conn:
            conn.executemany(
                "INSERT INTO publication_relevance VALUES (?,?,?,?,?) "
                "ON CONFLICT (publication_id, version) DO UPDATE SET "
                "label = excluded.label, basis = excluded.basis, hits = excluded.hits",
                [(pid, version, label, basis, n) for pid, label, basis, n in rows],
            )

    def relevance(self, version: str) -> dict[str, tuple[str, str, int]]:
        """publication_id -> (label, basis, hits) for rule ``version``."""
        rows = self._conn.execute(
            "SELECT publication_id, label, basis, hits FROM publication_relevance "
            "WHERE version = ?",
            (version,),
        )
        return {r[0]: (r[1], r[2], int(r[3])) for r in rows}

    def add_leads(
        self,
        leads: Iterable[tuple[str, str, str, str, str]],
        now: datetime | None = None,
    ) -> int:
        """Record (url, title, published, source, orgs) leads; returns how many are new.

        A link seen before keeps its status, so a dismissed lead stays dismissed.
        """
        stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
        with self._transaction() as conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO deal_leads "
                "(url, title, published, source, orgs, first_seen) VALUES (?,?,?,?,?,?)",
                [(*lead, stamp) for lead in leads],
            )
            return conn.total_changes - before

    def leads(self, status: str = "new") -> list[tuple[str, str, str, str, str]]:
        """(url, title, published, source, orgs) with ``status``, newest first."""
        rows = self._conn.execute(
            "SELECT url, title, published, source, orgs FROM deal_leads "
            "WHERE status = ? ORDER BY published DESC, url",
            (status,),
        )
        return [tuple(r) for r in rows]

    def set_lead_status(self, urls: Iterable[str], status: str) -> None:
        with self._transaction() as conn:
            conn.executemany(
                "UPDATE deal_leads SET status = ? WHERE url = ?",
                [(status, u) for u in urls],
            )

    def open_candidates(self) -> int:
        row = self._conn.execute(
            "SELECT count(*) FROM monitor_candidates WHERE reviewed = 0"
        ).fetchone()
        return int(row[0])

    def counts(self) -> dict[str, int]:
        """Row counts per table, for migration checks."""
        tables = (
            "publication_orgs",
            "fetch_runs",
            "publication_tags",
            "monitor_candidates",
            "monitor_seen",
            "snapshots",
            "events",
            "publication_relevance",
            "deal_leads",
        )
        return {
            t: int(self._conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
            for t in tables
        }
