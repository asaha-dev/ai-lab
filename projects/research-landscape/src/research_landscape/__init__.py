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
    deal_batch.add_argument("file", type=Path, nargs="?", help="links, one per line")
    deal_batch.add_argument(
        "--leads", action="store_true", help="process new leads from `deal discover`"
    )
    deal_batch.add_argument("--model", help="use only this model")
    deal_batch.add_argument("--mode", choices=["single", "panel"], default="single")
    deal_commands.add_parser(
        "discover", help="scan press-release feeds for new deal leads"
    )
    deal_commands.add_parser("list", help="show drafts awaiting review")
    deal_approve = deal_commands.add_parser("approve", help="approve a draft")
    deal_approve.add_argument("id")
    deal_approve.add_argument(
        "--status", choices=["verified", "unverified"], help="override the status"
    )
    commands.add_parser(
        "trials", help="refresh trials sponsored by AI-native drug developers"
    )
    commands.add_parser(
        "weekly", help="back up, refresh every source and rebuild (for the timer)"
    )
    commands.add_parser("fda-devices", help="refresh the FDA AI-enabled device list")
    rel = commands.add_parser("relevance", help="judge which papers are about AI")
    rel_commands = rel.add_subparsers(dest="relevance_command", required=True)
    rel_run = rel_commands.add_parser("run", help="judge every linked paper")
    rel_run.add_argument(
        "--fetch-body",
        action="store_true",
        help="first fetch the opening pages of open-access papers from PMC",
    )
    rel_sample = rel_commands.add_parser("sample", help="write papers to label")
    rel_sample.add_argument("out", type=Path)
    rel_sample.add_argument("--n", type=int, default=100)
    rel_sample.add_argument("--seed", type=int, default=20261226)
    rel_score = rel_commands.add_parser("score", help="score the rule on labels")
    rel_score.add_argument("labelled", type=Path)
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
    if args.command == "relevance":
        return _relevance(args)
    if args.command == "trials":
        return _trials()
    if args.command == "weekly":
        return _weekly()
    if args.command == "fda-devices":
        return _fda_devices()
    if args.window_to is not None and args.window_from is None:
        parser.error("--to needs --from")
    window = None
    if args.window_from is not None:
        window = (args.window_from, args.window_to or date.today())
        if window[0] > window[1]:
            parser.error("--from must not be after --to")
    return _publications(args.org, args.since, window)


def _fda_devices() -> int:
    from lab_datasets.http import SourceError, default_client
    from lab_storage import LocalStorage

    from research_landscape import fda_devices

    storage = LocalStorage()
    try:
        with default_client() as http:
            path = fda_devices.fetch(http, storage)
    except SourceError as e:
        print(f"FDA device list: {e}", file=sys.stderr)
        return 1
    found = fda_devices.latest(storage)
    count = len(found[0]) if found else 0
    print(f"{count} devices stored in {path}")
    return 0


def _weekly() -> int:
    from datetime import UTC, datetime

    from lab_storage import LocalStorage

    from research_landscape import weekly
    from research_landscape.monitoring.run import main as monitor
    from research_landscape.queue import QueueBusy, exclusive
    from research_landscape.state import APPLICATION, LandscapeState, state_path

    storage = LocalStorage()
    started = datetime.now(UTC)
    stamp = started.strftime("%Y-%m-%dT%H%M%S")

    def backup() -> int:
        target = storage.path(f"backups/{APPLICATION}-{stamp}") / "landscape.sqlite"
        with LandscapeState(state_path(storage)) as state:
            state.backup(target)
        print(f"backed up to {target}")
        return 0

    relevance_args = argparse.Namespace(relevance_command="run", fetch_body=True)
    steps: list[weekly.Step] = [
        ("backup", backup),
        (
            "publications",
            lambda: _publications(None, date.today() - timedelta(days=730), None),
        ),
        ("monitor", monitor),
        ("trials", _trials),
        ("fda-devices", _fda_devices),
        ("relevance", lambda: _relevance(relevance_args)),
        ("build", lambda: _build(None, local=True)),
    ]
    lock = storage.state(APPLICATION) / "weekly"
    try:
        with exclusive(lock, busy="a weekly run is already in progress"):
            results = weekly.run_steps(steps)
    except QueueBusy as e:
        print(e, file=sys.stderr)
        return 1
    text = weekly.report(results, started)
    path = weekly.save_report(text, storage.state(APPLICATION) / "runs", started)
    print(f"{text}\nreport: {path}")
    return 0 if all(r.ok for r in results) else 1


def _discover() -> int:
    from lab_datasets.http import RequestCounter, default_client
    from lab_industry import load_dataset
    from lab_releases.sources.rss import FeedClient
    from lab_storage import LocalStorage

    from research_landscape import discovery
    from research_landscape.state import LandscapeState, state_path

    counter = RequestCounter()
    with default_client(counter=counter) as http:
        entries = list(FeedClient(http).entries(discovery.feeds()))
    leads = discovery.match(entries, load_dataset().orgs)
    with LandscapeState(state_path(LocalStorage())) as state:
        new = state.add_leads(
            (lead.url, lead.title, lead.published, lead.source, ",".join(lead.orgs))
            for lead in leads
        )
        waiting = state.leads("new")
    print(f"{len(entries)} feed entries, {len(leads)} look like AI deals, {new} new")
    if waiting:
        print(f"{len(waiting)} leads waiting (`deal batch --leads` sends them):")
        for _url, title, published, _source, orgs in waiting:
            print(f"  {published or '----------'}  {orgs:24}  {title[:80]}")
    print(f"requests: {counter.summary()}")
    return 0


def _trials() -> int:
    from lab_datasets.http import RequestCounter, SourceError, default_client
    from lab_storage import LocalStorage

    from research_landscape import trials

    storage = LocalStorage()
    counter = RequestCounter()
    with (
        default_client(counter=counter) as http,
        trials.TrialStore(storage.database("clinical-trials")) as store,
    ):
        for org, phrases in trials.sponsors().items():
            try:
                studies = [
                    s
                    for phrase in phrases
                    for s in trials.fetch(http, phrase)
                    if trials.sponsored_by(trials.parse(s, org), phrases)
                ]
            except SourceError as e:
                print(f"{org}: failed: {e}", file=sys.stderr)
                return 1
            new = store.upsert(org, studies)
            print(f"{org}: {len(studies)} trials ({new} new)")
        print(f"{store.count()} trials stored; requests: {counter.summary()}")
    return 0


def _relevance(args: argparse.Namespace) -> int:
    from lab_datasets.http import RequestCounter, default_client
    from lab_publications import open_store as open_publications
    from lab_storage import LocalStorage

    from research_landscape import relevance, relevance_run
    from research_landscape.fulltext import fetch_abstracts, fetch_excerpts
    from research_landscape.state import LandscapeState, state_path

    storage = LocalStorage()
    with (
        open_publications(storage) as publications,
        LandscapeState(state_path(storage)) as state,
    ):
        papers = publications.get_many(state.linked_publication_ids())
        if args.relevance_command == "run" and args.fetch_body:
            pmcids = relevance_run.needs_body(papers)
            counter = RequestCounter()
            with default_client(counter=counter) as http:
                done = fetch_excerpts(
                    pmcids,
                    storage,
                    http,
                    progress=lambda i, n: print(
                        f"\r  bodies {i}/{n}", end="", flush=True
                    ),
                )
            print(f"\nbodies: {done.with_body} of {done.requested} new")
            with default_client(counter=counter) as http:
                abstracts = fetch_abstracts(
                    relevance_run.needs_abstract(papers), storage, http
                )
            print(
                f"abstracts: {abstracts.with_body} of {abstracts.requested} new; "
                f"requests: {counter.summary()}"
            )
        judged = relevance_run.judge_all(papers, storage)
        if args.relevance_command == "run":
            state.put_relevance(
                relevance.VERSION,
                [(pid, r.label, r.basis, r.hits) for pid, r in judged.items()],
            )
            print(relevance_run.summary(judged))
        elif args.relevance_command == "sample":
            n = relevance_run.write_sample(papers, judged, args.out, args.n, args.seed)
            print(
                f"{n} papers written to {args.out}; fill in your_label (ai or not_ai)"
            )
        else:
            print(relevance_run.score(args.labelled, judged))
    return 0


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

    from research_landscape import discovery, fda_devices
    from research_landscape.report import render
    from research_landscape.state import APPLICATION, LandscapeState, state_path
    from research_landscape.trials import TrialStore

    storage = LocalStorage()
    data = load_dataset()
    today = date.today()
    with TrialStore(storage.database("clinical-trials")) as trial_store:
        trials, trials_retrieved = trial_store.trials(), trial_store.last_retrieved()
    fda = fda_devices.latest(storage)
    devices, devices_retrieved = fda if fda else ([], None)
    org_devices = fda_devices.by_org(devices, discovery.org_patterns(data.orgs))
    with (
        open_publications(storage) as publications,
        LandscapeState(state_path(storage)) as state,
    ):
        papers = {
            org: state.papers_for(publications, org, date.min, today)
            for org in data.orgs
        }
        from research_landscape import relevance

        judged = state.relevance(relevance.VERSION)
        # No papers_ai until relevance has run, so the metric is never a false 0.
        ai_ids: set[str] | None = (
            {pid for pid, (label, _, _) in judged.items() if label == "ai"}
            if judged
            else None
        )
        # Timeline data: snapshots cannot be recovered later, so every build
        # records today's counts; events are derived and simply rebuilt.
        from research_landscape import timeline

        rows = [
            (s.org, s.metric, s.value)
            for s in timeline.snapshot(
                data, papers, state.open_candidates(), today, ai_ids, trials
            )
        ]
        if devices:
            rows.append(("*", "fda_ai_devices_total", float(len(devices))))
        state.put_snapshot(today, rows)
        state.replace_events(
            timeline.as_rows(timeline.events(data, papers, trials, org_devices))
        )
    target = output or storage.results(APPLICATION) / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    page = render(
        data,
        papers,
        today,
        local=local,
        trials=trials,
        trials_retrieved=trials_retrieved,
        devices_per_year=fda_devices.per_year(devices, since=today.year - 5),
        org_devices=org_devices,
        devices_retrieved=devices_retrieved,
    )
    target.write_text(page, encoding="utf-8")
    print(target)
    return 0


def _deal(args: argparse.Namespace) -> int:
    from lab_datasets.http import SourceError
    from lab_industry.schemas import Status
    from lab_storage import LocalStorage
    from pydantic import ValidationError

    from research_landscape import deal_intake
    from research_landscape.state import LandscapeState, state_path

    if args.deal_command == "discover":
        return _discover()
    if args.deal_command == "batch":
        if (args.file is None) == (not args.leads):
            print("give a file of links or --leads, not both", file=sys.stderr)
            return 2
        if args.leads:
            with LandscapeState(state_path(LocalStorage())) as state:
                urls = [lead[0] for lead in state.leads("new")]
        else:
            lines = args.file.read_text(encoding="utf-8").splitlines()
            urls = [u.strip() for u in lines if u.strip() and not u.startswith("#")]
        if not urls:
            print("nothing to process")
            return 0
        page = deal_intake.queue(LocalStorage()).page
        print(f"watch progress at {page}")
        from research_landscape.queue import QueueBusy

        try:
            work = deal_intake.run_batch(urls, date.today(), args.model, args.mode)
        except QueueBusy as e:
            print(e, file=sys.stderr)
            return 1
        if args.leads:  # marked only once processed, so a refused batch keeps them
            with LandscapeState(state_path(LocalStorage())) as state:
                state.set_lead_status(urls, "sent")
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
