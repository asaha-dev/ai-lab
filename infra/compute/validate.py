"""Offline validation by default; optional read-only runtime preflight."""

import argparse
import ast
import os
import shutil
import subprocess
import sys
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
                        nargs="?", default="offline")
    args = parser.parse_args()
    {"offline": offline, "local": local, "gcp": gcp, "runpod": runpod}[args.target]()
    print(f"{args.target}: checks completed; not a live inference certification.")


if __name__ == "__main__":
    main()
