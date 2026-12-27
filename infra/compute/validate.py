"""Offline validation by default; optional read-only runtime preflight."""

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
INFRA = ROOT / "infra"


def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def offline():
    for path in INFRA.rglob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in INFRA.rglob("*.yaml"):
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping: {path}")
    for name in ("gpu-smoke-test", "inference"):
        path = INFRA / f"compute/gcp/gke/jobs/{name}.yaml"
        job = yaml.safe_load(path.read_text())
        spec = job["spec"]
        pod = spec["template"]["spec"]
        if (
            job["kind"] != "Job"
            or spec["backoffLimit"] != 0
            or not 0 < spec["activeDeadlineSeconds"] <= 1800
            or pod["restartPolicy"] != "Never"
            or pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] != "1"
        ):
            raise ValueError(f"Unsafe or unexpected pilot job: {path}")
    run(sys.executable, "-m", "pytest", "tests/test_home_ai_lab.py",
        "tests/test_compute_pilots.py", "-q")
    run(sys.executable, "-m", "ruff", "check", "infra",
        "tests/test_home_ai_lab.py", "tests/test_compute_pilots.py")


def local():
    run(sys.executable, str(INFRA / "compute/local/runner.py"), "--inspect")
    if shutil.which("ollama"):
        run("ollama", "ps")
    else:
        print("Ollama CLI not on PATH; inspect its host separately.")


def gcp():
    project = os.environ["GCP_PROJECT"]
    region = os.environ["GCP_REGION"]
    run("gcloud", "projects", "describe", project)
    run("gcloud", "billing", "projects", "describe", project)
    run("gcloud", "services", "list", "--enabled", "--project", project)
    run("gcloud", "compute", "regions", "describe", region,
        "--project", project, "--format=value(quotas)")
    print("Review billing, APIs, GPU quotas and capacity manually.")


def runpod():
    run(sys.executable, str(INFRA / "compute/runpod/pod.py"), "list")
    print("Read-only API check; review GPU pricing and capacity in console.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["offline", "local", "gcp", "runpod"],
                        nargs="?", default=None)
    parser.add_argument("--profile", choices=["quick", "regression", "preflight",
                        "smoke", "benchmark", "stress", "resilience", "full"])
    parser.add_argument("--backend", choices=["local", "gcp", "runpod", "all"],
                        default="local")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.target and args.profile:
        parser.error("Choose a legacy target or a profile, not both")
    profile = args.profile or ("preflight" if args.target not in (None, "offline") else "quick")
    backend = args.target if args.target not in (None, "offline") else args.backend
    checks = []
    providers = {"local": local, "gcp": gcp, "runpod": runpod}
    if profile in ("quick", "regression", "full"):
        checks.append(("offline", offline))
    if profile in ("regression", "full"):
        checks.append(("non_neo4j_tests", lambda: run(
            sys.executable, "-m", "pytest", "-m", "not neo4j", "-q")))
    if profile in ("preflight", "full"):
        checks.extend(providers.items() if backend == "all" else [(backend, providers[backend])])
    if profile == "resilience":
        checks.append(("offline_lifecycle_guards", lambda: run(
            sys.executable, "-m", "pytest", "tests/test_compute_pilots.py", "-q")))
    pending = []
    if profile in ("smoke", "benchmark", "stress", "full"):
        pending.append("Live execution requires manual backend instructions; not implemented in validator")
    if profile == "resilience":
        pending.append("Live failure injection and recovery not implemented")
    if profile in ("regression", "full"):
        pending.append("Live provider and Neo4j integration not executed")
    report_dir = None
    if args.report:
        from lab_storage import LocalStorage

        report_dir = LocalStorage().path(f"results/validation/{backend}")
        report_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, check in checks:
        start = time.monotonic()
        try:
            check()
            status = "pass"
        except Exception as exc:
            print(f"{name}: failed ({type(exc).__name__})", file=sys.stderr)
            status = "fail"
        results.append({"check": name, "status": status,
                        "seconds": round(time.monotonic() - start, 3)})
    results.extend({"check": name, "status": "skip"} for name in pending)
    failed = any(r["status"] == "fail" for r in results)
    status = "fail" if failed else "partial" if pending else "pass"
    if report_dir is not None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True).strip()
        report = {"schema_version": 1, "git_commit": commit, "profile": profile,
                  "backend": backend, "status": status, "checks": results,
                  "model_revision": None, "hardware": None, "precision": None,
                  "cost_usd": None}
        path = report_dir / f"{time.time_ns()}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(path)
    print(f"{profile}/{backend}: {status}")
    if failed or pending:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
