"""Offline checks for compute pilot configuration and lifecycle safeguards."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

INFRA = Path(__file__).resolve().parents[1] / "infra"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, INFRA / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["gpu-smoke-test", "inference"])
def test_gke_job_is_bounded(name):
    job = yaml.safe_load(
        (INFRA / f"compute/gcp/gke/jobs/{name}.yaml").read_text()
    )
    spec = job["spec"]
    assert spec["backoffLimit"] == 0
    assert 0 < spec["activeDeadlineSeconds"] <= 1800
    assert spec["ttlSecondsAfterFinished"] > 0
    pod = spec["template"]["spec"]
    assert pod["restartPolicy"] == "Never"
    assert pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"


@pytest.mark.parametrize("argv", [["create"], ["terminate", "abc"]])
def test_runpod_requires_explicit_confirmation(monkeypatch, argv):
    pod = load("pilot_pod", "compute/runpod/pod.py")
    monkeypatch.setattr(sys, "argv", ["pod.py", *argv])
    monkeypatch.setattr(pod, "request", lambda *a: pytest.fail("Unexpected API call"))
    with pytest.raises(SystemExit) as exc:
        pod.main()
    assert exc.value.code == 2


def test_runpod_list_does_not_expose_environment(monkeypatch, capsys):
    pod = load("pilot_pod", "compute/runpod/pod.py")
    monkeypatch.setattr(sys, "argv", ["pod.py", "list"])

    def request(method, path):
        assert (method, path) == ("GET", "/pods")
        return [{"id": "abc", "env": {"SECRET": "hidden"}}]

    monkeypatch.setattr(pod, "request", request)
    pod.main()
    assert json.loads(capsys.readouterr().out) == {"id": "abc"}


def test_local_runner_forwards_device(monkeypatch):
    runner = load("pilot_local", "compute/local/runner.py")
    monkeypatch.setattr(sys, "argv", ["runner.py", "--device", "xpu"])

    def run(args, *, env, check):
        assert Path(args[1]).is_file()
        assert env["INFERENCE_DEVICE"] == "xpu"
        assert check

    monkeypatch.setattr(runner.subprocess, "run", run)
    runner.main()
