# Infrastructure

Portable infrastructure definitions for local containers, Kubernetes and cloud deployments. Keep credentials and deployment-specific secrets outside Git.

## Local Neo4j

`local/compose.yaml` runs Neo4j 5.26 Community bound to `127.0.0.1` only. Compose reads the password from `local/.env`, which Git ignores; `local/.env.example` shows the one variable it needs. To create it with a random password:

```bash
cd infra/local
umask 077
printf 'NEO4J_PASSWORD=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" > .env
```

Start it, then run the integration tests against it from the repository root:

```bash
docker compose -f infra/local/compose.yaml up -d --wait
set -a; . infra/local/.env; set +a
NEO4J_URI=bolt://localhost:7687 uv run --all-packages pytest tests/integration -m neo4j -v
```

The tests load a small synthetic fixture namespaced `Pytest*`/`pytest-*` and delete only those nodes afterwards. `docker compose -f infra/local/compose.yaml down` stops the container and keeps the `neo4j-data` volume; adding `-v` deletes the volume.

Docker Engine can run directly inside WSL2 Ubuntu (systemd enabled) without Docker Desktop; follow Docker's apt instructions for Ubuntu and add your user to the `docker` group. Neo4j itself needs nothing else: the same tests also pass against a Neo4j 5.26 Community tarball started on the default ports.

## Local names for local servers

`local/Caddyfile` puts the lab's local servers behind one port with readable names, using [Caddy](https://caddyserver.com/) as a reverse proxy:

```bash
caddy run --config infra/local/Caddyfile
```

| Name | Forwards to |
| --- | --- |
| http://localhost:8080 | An index of the names below |
| http://landscape.localhost:8080 | The locally built landscape page (`127.0.0.1:8765`) |
| http://data.localhost:8080 | Datasette over the SQLite stores (`127.0.0.1:8001`) |
| http://graph.localhost:8080 | Neo4j Browser (`127.0.0.1:7474`) |
| http://ollama.localhost:8080 | The Ollama API (`127.0.0.1:11434`) |

Browsers resolve every `*.localhost` name to the local machine, so no hosts-file entries are needed. Port 8080 avoids needing root for port 80, HTTPS and the admin API are off, and Caddy binds only to `127.0.0.1`. Each backend has to be running on its own; a name whose backend is down returns 502. The proxy is optional: the backends stay reachable on their own ports.

## Scheduled Research Landscape runs

`local/systemd/` holds two systemd user timers:

| Timer | When | Runs |
| --- | --- | --- |
| `research-landscape-weekly.timer` | Mondays 07:00 (up to 10 min later) | `research-landscape weekly`: back up the state database, refresh publications, monitor feeds, trials, FDA devices and relevance, rebuild the local page |
| `research-landscape-discover.timer` | every four hours | `research-landscape deal discover`: scan press-release feeds for deal leads (the feeds show only their latest 20 entries) |

Install by linking the units from the repository and enabling the timers:

```bash
systemctl --user link infra/local/systemd/*.service infra/local/systemd/*.timer
systemctl --user enable --now research-landscape-weekly.timer research-landscape-discover.timer
systemctl --user list-timers 'research-landscape*'
journalctl --user -u research-landscape-weekly.service   # output of past runs
```

The units are linked, so they point at this checkout: switching to a branch without them breaks the timers until you switch back. Under WSL, timers run only while WSL is running; `Persistent=true` runs a missed refresh when it next starts. Each weekly run also writes a report to `state/research-landscape/runs/` in the data root. Model work is left out of the timers on purpose: `deal batch --leads` uses the local models and its drafts need review, so it stays a manual step.
