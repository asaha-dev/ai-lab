# RunPod pilot (manual lifecycle)

Use a personal account and review the current REST API schema at https://docs.runpod.io/api-reference before creating a paid pod. This adapter is untested against the live service. Build and push the shared inference image to a registry accessible by RunPod; use a public image containing no private data or credentials. Set RUNPOD_IMAGE to its immutable digest and RUNPOD_API_KEY locally. Review GPU availability and actual hourly price in the console first. No price cap is enforced by this adapter.

From repository root:

```bash
python infra/compute/runpod/pod.py list
python infra/compute/runpod/pod.py create --confirm-paid
python infra/compute/runpod/pod.py status POD_ID
```

Record the returned pod ID. Collect container logs in the RunPod console before terminating; the shared workload emits JSONL to stdout. A one-shot container exit does not guarantee billing stops and may be restarted by the platform. Monitor immediately, then terminate explicitly:

```bash
python infra/compute/runpod/pod.py terminate POD_ID --confirm-delete
python infra/compute/runpod/pod.py list
```

Verify termination in the console. If creation times out, list pods before retrying to avoid duplicate charges. No automatic cleanup, log retrieval or cost reconciliation is implemented yet. Never leave a pilot unattended. No network ports are requested.
