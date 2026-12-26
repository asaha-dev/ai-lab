"""Research Landscape: a refreshable map of AI in pharma and biotech.

research-landscape validate       check the curated industry data
research-landscape publications   refresh organisation publications
research-landscape monitor        run the literature and release monitor
research-landscape build          render the HTML page
research-landscape deal add URL   draft a deal from an announcement (local model)
research-landscape deal list      show drafts awaiting review
research-landscape deal approve ID  move a reviewed draft into deals.yaml
"""

import argparse
import os
import sys
from datetime import date, timedelta
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research-landscape")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="validate the curated industry data")
    pubs = commands.add_parser("publications", help="refresh organisation papers")
    pubs.add_argument("--org", action="append", help="organisation id; repeatable")
    pubs.add_argument(
        "--since",
        type=date.fromisoformat,
        default=date.today() - timedelta(days=730),
        help="first run window start (ISO date)",
    )
    pubs.add_argument(
        "--from",
        dest="window_from",
        type=date.fromisoformat,
        help="backfill: fetch exactly this window and leave watermarks alone",
    )
    pubs.add_argument(
        "--to",
        dest="window_to",
        type=date.fromisoformat,
        help="backfill window end (default: today)",
    )
    monitor_cmd = commands.add_parser("monitor", help="run the weekly monitor")
    monitor_cmd.add_argument(
        "--days",
        type=int,
        default=None,
        help="ignore dated items older than this many days (default 14)",
    )
    deal = commands.add_parser("deal", help="draft, list and approve deals")
    deal_commands = deal.add_subparsers(dest="deal_command", required=True)
    deal_add = deal_commands.add_parser("add", help="draft a deal from a link")
    deal_add.add_argument("url")
    deal_add.add_argument(
        "--text-file",
        type=Path,
        help="use this saved page text instead of fetching (for sites that block)",
    )
    deal_add.add_argument("--model", help="use only this model (to compare models)")
    deal_add.add_argument(
        "--mode",
        choices=["single", "panel"],
        default="single",
        help="panel: two extractors and a critic model, then the code checks",
    )
    deal_batch = deal_commands.add_parser(
        "batch", help="draft deals from a file of links, one per line"
    )
    deal_batch.add_argument("file", type=Path)
    deal_batch.add_argument("--model", help="use only this model")
    deal_batch.add_argument("--mode", choices=["single", "panel"], default="single")
    deal_commands.add_parser("list", help="show drafts awaiting review")
    deal_approve = deal_commands.add_parser("approve", help="approve a draft")
    deal_approve.add_argument("id")
    deal_approve.add_argument(
        "--status", choices=["verified", "unverified"], help="override the status"
    )
    build = commands.add_parser("build", help="render the HTML page")
    build.add_argument(
        "--local",
        action="store_true",
        help="add links to local tools such as the deal intake queue",
    )
    build.add_argument(
        "--output",
        type=Path,
        help="default: results/research-landscape/index.html in the data root",
    )
    args = parser.parse_args(argv)

    if args.command == "validate":
        from lab_industry import DataError, load_dataset

        try:
            data = load_dataset()
        except DataError as e:
            print(e, file=sys.stderr)
            return 1
        print(f"{len(data.orgs)} organisations, {len(data.deals)} deals: valid")
        return 0
    if args.command == "monitor":
        from research_landscape.monitoring.run import main as monitor

        return monitor() if args.days is None else monitor(args.days)
    if args.command == "build":
        return _build(args.output, args.local)
    if args.command == "deal":
        return _deal(args)
    if args.window_to is not None and args.window_from is None:
        parser.error("--to needs --from")
    window = None
    if args.window_from is not None:
        window = (args.window_from, args.window_to or date.today())
        if window[0] > window[1]:
            parser.error("--from must not be after --to")
    return _publications(args.org, args.since, window)


def _publications(
    org_ids: list[str] | None, since: date, window: tuple[date, date] | None
) -> int:
    from lab_datasets.http import RequestCounter, SourceError, default_client
    from lab_industry import load_dataset
    from lab_publications import Source
    from lab_publications import open_store as open_publications
    from lab_publications.sources.europepmc import EuropePMCClient
    from lab_publications.sources.openalex import OpenAlexClient
    from lab_storage import LocalStorage

    from research_landscape.publications import AffiliationSearch, refresh
    from research_landscape.state import LandscapeState, state_path

    orgs = load_dataset().orgs
    unknown = set(org_ids or ()) - orgs.keys()
    if unknown:
        print(f"unknown organisation: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    selected = [orgs[i] for i in org_ids] if org_ids else list(orgs.values())
    storage = LocalStorage()
    counter = RequestCounter()
    with (
        default_client(counter=counter) as http,
        open_publications(storage) as publications,
        LandscapeState(state_path(storage)) as state,
    ):
        clients: dict[Source, AffiliationSearch] = {
            # Large pages: a backfill needs far fewer requests.
            Source.EUROPEPMC: EuropePMCClient(http, page_size=1000),
            Source.OPENALEX: OpenAlexClient(
                http, api_key=os.getenv("OPENALEX_API_KEY")
            ),
        }
        try:
            refreshed = refresh(
                selected,
                clients,
                publications,
                state,
                default_start=since,
                today=date.today(),
                window=window,
            )
        except SourceError as e:
            # Completed windows are stored; the failed one resumes next run.
            print(f"publication refresh stopped: {e}", file=sys.stderr)
            print(f"requests: {counter.summary()}", file=sys.stderr)
            return 1
        for r in refreshed:
            print(
                f"{r.org} {r.source}: {r.fetched} fetched, {r.new} new since {r.start}"
            )
    print(f"requests: {counter.summary()}")
    return 0


def _build(output: Path | None, local: bool = False) -> int:
    from lab_industry import load_dataset
    from lab_publications import open_store as open_publications
    from lab_storage import LocalStorage

    from research_landscape.report import render
    from research_landscape.state import APPLICATION, LandscapeState, state_path

    storage = LocalStorage()
    data = load_dataset()
    today = date.today()
    with (
        open_publications(storage) as publications,
        LandscapeState(state_path(storage)) as state,
    ):
        papers = {
            org: state.papers_for(publications, org, date.min, today)
            for org in data.orgs
        }
        # Timeline data: snapshots cannot be recovered later, so every build
        # records today's counts; events are derived and simply rebuilt.
        from research_landscape import timeline

        state.put_snapshot(
            today,
            [
                (s.org, s.metric, s.value)
                for s in timeline.snapshot(data, papers, state.open_candidates(), today)
            ],
        )
        state.replace_events(timeline.as_rows(timeline.events(data, papers)))
    target = output or storage.results(APPLICATION) / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(data, papers, today, local=local), encoding="utf-8")
    print(target)
    return 0


def _deal(args: argparse.Namespace) -> int:
    from lab_datasets.http import SourceError
    from lab_industry.schemas import Status
    from lab_storage import LocalStorage
    from pydantic import ValidationError

    from research_landscape import deal_intake

    if args.deal_command == "batch":
        lines = args.file.read_text(encoding="utf-8").splitlines()
        urls = [u.strip() for u in lines if u.strip() and not u.startswith("#")]
        page = deal_intake.queue(LocalStorage()).page
        print(f"watch progress at {page}")
        work = deal_intake.run_batch(urls, date.today(), args.model, args.mode)
        states = [i.state for i in work.items]
        print(", ".join(f"{states.count(s)} {s}" for s in ("drafted", "failed")))
        return 0
    if args.deal_command == "list":
        storage = LocalStorage()
        drafts = deal_intake.load_drafts(storage)
        for draft in drafts.values():
            print(deal_intake.show(draft), end="\n\n")
        failures = deal_intake.load_failures(storage)
        for url, failure in failures.items():
            print(f"FAILED {url}\n  {failure['date']}: {failure['error']}")
        print(
            f"{len(drafts)} drafts, {len(failures)} failed links in "
            f"{deal_intake.drafts_dir(storage)}"
        )
        return 0
    if args.deal_command == "approve":
        status = Status(args.status) if args.status else None
        try:
            deal = deal_intake.approve(args.id, status)
        except (KeyError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
        print(f"approved {deal.id} into deals.yaml; review the diff and commit it")
        return 0
    try:
        draft = deal_intake.add(
            args.url, args.text_file, date.today(), args.model, args.mode
        )
    except (SourceError, ValidationError) as e:
        # No draft was produced: keep the link so it can be retried.
        deal_intake.record_failure(LocalStorage(), args.url, str(e), date.today())
        print(e, file=sys.stderr)
        print(
            "if the site blocks automated clients, save the page text and use "
            "--text-file",
            file=sys.stderr,
        )
        return 1
    print(deal_intake.show(draft))
    print(f"draft saved in {deal_intake.drafts_dir(LocalStorage())}")
    return 0
