# Research Landscape

A refreshable map of how large pharmaceutical companies and AI-native biotechs are using AI: which partnerships they sign and on what terms, what compute and data they have access to, which modalities and disease areas they target, what they publish, how far their AI-derived molecules have progressed, and how regulators are responding.

It is an independent, general-purpose study built only from publicly available information. It is not affiliated with, commissioned by or written from the perspective of any company it covers, and it carries no employer data, criteria or recommendations.

The output is a single self-contained HTML page with an industry overview, one tab per organisation, a sortable deal ledger and cross-cutting views (deal structures, compute, value-chain focus, publications, clinical progress, FDA).

## How it works

The application owns its configuration and review state. Publications, technology releases and the curated industry records are shared data products in `packages/`, so other workstreams can read them without depending on this project.

```
 Europe PMC  OpenAlex  PubMed  arXiv  Semantic Scholar       GitHub  RSS
      └────────┴─────────┴──────┴────────┘                      └──┬──┘
                         │ lab_publications.sources          lab_releases.sources
                         ▼                                         ▼
           databases/publications.sqlite          databases/technology-releases.sqlite
           (deduplicated on DOI, PMID, PMCID,     (GitHub repositories, blog and
            arXiv, OpenAlex and S2 ids)             essay posts)
                         │                                         │
                         └──────────────┬──────────────────────────┘
 packages/industry/data/*.yaml          │  research_landscape
 (curated deals, profiles, assets) ─────┤  publications: organisation affiliation search
                                        │  monitoring: axes in profiles.yaml → candidates
                                        ▼
                     state/research-landscape/landscape.sqlite
                     (organisation links, fetch watermarks, tags, review history)
                                        │  report
                                        ▼
                     results/research-landscape/index.html
```

Paths are relative to `LAB_DATA_ROOT`.

- **Curated facts** change only through review. Each record is validated against a schema, so a malformed edit fails loudly instead of breaking the page.
- **Publications** are refreshed per organisation from Europe PMC and OpenAlex. Each run starts 14 days before the previous run's end, so late-indexed papers are still caught. A paper found by several sources is stored once, with each source's record kept as provenance. A backfill (`--from`/`--to`) fetches exactly the given window and leaves the watermarks alone, so filling in history never moves the point the weekly run continues from.
- **Monitoring** runs the axes in `src/research_landscape/monitoring/profiles.yaml`. Every fetched item is stored in its data product; items that pass an axis's keyword filter become review candidates, and every fetched id is marked seen so it is not proposed twice. A source that fails is logged and skipped; the rest of the run continues.
- **The page** is rendered from the curated records and the stored publications by `research_landscape.report`, a pure function over a Jinja template. It loads nothing from the network and shows every section when JavaScript is off.

## Running

From the repository root, with optional API settings loaded from `$LAB_DATA_ROOT/secrets/research-landscape.env` (see `.env.example`):

```bash
uv sync --all-packages
uv run research-landscape validate                    # check the curated data
uv run research-landscape publications --since 2026-11-26   # first run: start date
uv run research-landscape publications                # later runs: continue from watermarks
uv run research-landscape publications --from 2024-11-01 --to 2026-11-26 [--org roche]  # backfill
uv run research-landscape monitor --days 30           # literature and release monitoring (default 14 days)
uv run research-landscape build                       # render the HTML page
uv run streamlit run projects/research-landscape/src/research_landscape/monitoring/review.py
```

If a source is down, `publications` stops with a message and exit code 1; finished windows are kept and the failed one resumes on the next run. `monitor` skips failing sources and returns 1 only when nothing was fetched. Many feeds return their whole archive and arXiv returns its latest matches whatever their age, so dated items older than `--days` are dropped before storage; undated items are kept. Both commands print how many requests they sent to each host. Requests are spaced per source (arXiv 3 s, Semantic Scholar 1 s, PubMed 0.34 s or 0.11 s with a key, OpenAlex and Europe PMC 0.2 s), and 429 and 5xx responses are retried with backoff that honours `Retry-After`.

## Deal intake

Deals, compute clusters and regulatory events are not written by hand. A person pastes a link to a public announcement, a local model drafts the record, code checks it, and the person approves it:

```bash
uv run research-landscape deal add <url>                 # one extractor, one corrective retry
uv run research-landscape deal add <url> --mode panel    # two extractors and a critic model
uv run research-landscape deal add <url> --text-file page.txt   # for sites that block automated clients
uv run research-landscape deal list                      # drafts, problems, conflicts, failed links
uv run research-landscape deal approve <id> [--status verified]
```

The model returns each field with the sentence it came from. Code then checks that every quote appears in the page, parses amounts from the quotes into millions (the model never supplies the number), resolves party names to organisation profiles, and takes the announcement date from the URL or dateline when the page states one. A deal with the same two parties announced within two months of a known one is reconciled into it: the new link becomes another source, empty fields are filled, and differing values are recorded as conflicts rather than overwritten.

In panel mode, two extractors from different model families read the page independently and a third model chooses per field; the draft records where the extractors disagreed and which one the critic kept. Each role runs in its own `invoke_agent` span. The models for each role are set in `src/research_landscape/llm.yaml`; the critic's input is the page plus two candidates, so the model server needs a context of more than 4,096 tokens.

Drafts, the fetched page text and links that produced no draft (`failed.yaml`) live in `state/research-landscape/deal-drafts/` under the data root, outside the repository. `deal approve` refuses a draft that still lists problems or conflicts, writes the reviewed record into `packages/industry/data/deals.yaml`, and restores the file if the dataset no longer validates. The approved change then goes through a normal reviewed commit.

## Clinical trials, deal discovery and AI relevance

- `research-landscape trials` stores trials whose lead sponsor is an AI-native drug developer (`trial_sponsors.yaml`) in `databases/clinical-trials.sqlite`. The page credits ClinicalTrials.gov and shows the retrieval date, as its terms ask.
- `research-landscape deal discover` scans the feeds in `deal_feeds.yaml` (probed 2026-12-27; most wire services and newsrooms block automated readers) and records leads that name a tracked pharma or biotech organisation, use deal language and involve AI. `deal batch --leads` sends new leads through the intake.
- `research-landscape relevance run [--fetch-body]` judges whether each linked paper is about AI with a versioned keyword rule over the title, the abstract and, for open-access papers, the first pages of the body fetched from PMC. `relevance sample` and `relevance score` measure the rule against hand labels before the page counts only AI papers.
- `research-landscape fda-devices` downloads the FDA's list of AI-enabled medical devices (CSV) into `raw/fda-ai-devices/<date>/` with a manifest (URL, retrieval time, SHA-256, row count). The page shows authorizations per year and devices whose company names a tracked organisation; those devices also become timeline events. The FDA describes the list as not comprehensive.
- The relevance rule falls back to PubMed abstracts for papers stored without one, and rule version 3 stops counting bare "AI" in papers that define it as something else (aromatase inhibitor, for example).
- `research-landscape weekly` runs backup, publications, monitor, trials, FDA devices, relevance and build in order under a lock, records each step and writes a report; systemd timers for it and for discovery are in `infra/local/systemd/`.

## Timeline data

Every `build` also writes two tables into `landscape.sqlite`, so a timeline page can be added later without changing how data is collected:

- `snapshots` is append-only: one row per run date, organisation (or `*` for the whole landscape) and metric (`papers_total`, `papers_last_7_days`, `citations`, `deals`, `candidates_open`). Rerunning on the same day replaces that day's rows. These numbers cannot be reconstructed afterwards, which is why they are recorded on every build rather than when a page first needs them.
- `events` is derived and rebuilt on each build: every dated deal, compute cluster, regulatory event, discontinued asset and organisation-linked paper, with its date, the precision the source gave (`year`, `month` or `day`, so "2026-03" is never shown as 1 March), the organisations involved, the first source link and where the record lives.

`build --local` adds a "Processing (local)" link to the deal intake queue page; builds meant for publication leave it out.

## Reuse it for your own purposes

This project is meant to be forked and adapted. You can:

- swap in your own organisations, competitors or therapeutic areas in `packages/industry/data/`;
- change the publication window, search terms or tagging rules;
- add sources (for example ClinicalTrials.gov or your own deal database);
- use the deal ledger and structures as a starting point for your own analysis.

Treat it as a starting point rather than an authority. Facts are marked *verified* (press release, filing or two independent reports), *unverified* (single secondary source) or *memory* (not yet re-checked), and deal values are usually headline "up to" figures rather than cash paid. Check anything you plan to rely on.

## Curated data

`packages/industry/data/` holds one YAML list per record type (`segments.yaml`, `deals.yaml`, `compute.yaml`, `assets.yaml`, `regulatory.yaml`) and one file per organisation profile (`orgs/<id>.yaml`, where the filename must match the `id` inside). The loader validates every record against the Pydantic models in `lab_industry.schemas`, then checks the references between records: unique ids, known organisations and segments, and a segment in the organisation's own group. Every problem across all files is reported at once, with the file, record and field.

Money is always in millions of the stated currency (`millions: 115` is $115M). Partial dates are `2026-03` or `2022`. A `partner` or `developer` written as an id (`insilico`) must match a profile; organisations without one are written by name (`Acme Bio`).

JSON Schemas generated from the same models live in `packages/industry/schemas/`, and `packages/industry/.vscode/settings.json` maps them to the YAML files, so VS Code with the [YAML extension](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml) flags mistakes as you type. After changing a model, regenerate them; a test fails if they drift:

```bash
uv run python -m lab_industry.schema_export
```

## Development

From the repository root:

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy projects/research-landscape/src
uv run --all-packages pytest -q projects/research-landscape/tests
```

## Licence

- Code: [MIT](LICENSE).
- Curated data and page content (`packages/industry/data/`, generated pages): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse and adapt freely with attribution.

Publication and release metadata comes from [Europe PMC](https://europepmc.org/), [OpenAlex](https://openalex.org/), [PubMed](https://pubmed.ncbi.nlm.nih.gov/), [arXiv](https://arxiv.org/), [Semantic Scholar](https://www.semanticscholar.org/), GitHub and the publishers' feeds, and remains subject to their terms.

