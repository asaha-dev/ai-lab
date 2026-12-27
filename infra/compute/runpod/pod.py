"""Explicit RunPod REST lifecycle commands. No automatic provisioning."""

import argparse
import json
import os
from urllib.request import Request, urlopen

BASE = "https://rest.runpod.io/v1"


def request(method, path, payload=None):
    key = os.environ["RUNPOD_API_KEY"]
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=60) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    create = commands.add_parser("create")
    create.add_argument("--confirm-paid", action="store_true", required=True)
    for name in ("status", "terminate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("pod_id")
        if name == "terminate":
            cmd.add_argument("--confirm-delete", action="store_true", required=True)
    args = parser.parse_args()
    if args.command == "list":
        result = request("GET", "/pods")
    elif args.command == "create":
        result = request("POST", "/pods", {
            "name": "ai-lab-inference-pilot",
            "imageName": os.environ["RUNPOD_IMAGE"],
            "gpuTypeIds": [os.environ.get("RUNPOD_GPU_TYPE", "NVIDIA L4")],
            "gpuCount": 1,
            "cloudType": "SECURE",
            "containerDiskInGb": 30,
            "volumeInGb": 0,
            "env": {"MODEL_ID": "Qwen/Qwen2.5-1.5B-Instruct", "INFERENCE_DEVICE": "cuda"},
        })
    else:
        if not args.pod_id.isalnum():
            parser.error("Invalid pod ID")
        result = request(
            "DELETE" if args.command == "terminate" else "GET",
            "/pods/" + args.pod_id,
        )
    # Avoid printing API-returned environment variables or credentials.
    items = result if isinstance(result, list) else [result]
    for item in items:
        print(json.dumps({
            k: item[k] for k in ("id", "name", "desiredStatus", "costPerHr")
            if k in item
        }))


if __name__ == "__main__":
    main()
