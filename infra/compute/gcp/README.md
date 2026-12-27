# GCP GPU inference pilot

Manual, opt-in GKE Autopilot jobs. No credentials, project identifiers or paid deployment in CI. Use only personal/public data. The first run uses synthetic prompts and a public Qwen 1.5B model; it is a smoke test, not a quality benchmark. No public service or persistent GPU deployment.

## Prerequisites

Create a personal GCP project, enable billing, check regional L4 and total GPU quotas and set budget alerts (not a hard cap). Install gcloud, kubectl and gke-gcloud-auth-plugin. Copy config.example.env to .env, edit, then source it from this directory. Authenticate with gcloud auth login. Commands below are manual and billable. Check project and region before running.

```bash
gcloud services enable container.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com --project "$GCP_PROJECT"
gcloud container clusters create-auto "$GKE_CLUSTER" --region "$GCP_REGION" --project "$GCP_PROJECT"
gcloud container clusters get-credentials "$GKE_CLUSTER" --region "$GCP_REGION" --project "$GCP_PROJECT"
kubectl config current-context
kubectl create -f gke/jobs/gpu-smoke-test.yaml
kubectl wait --for=condition=complete job/gpu-smoke-test --timeout=20m
kubectl logs job/gpu-smoke-test
```

## Inference

Create a Docker repository and build the image from the repository root. Cloud Build identity needs Artifact Registry write permission; the GKE node identity needs read permission. Use narrowly scoped IAM grants if required. Do not use service account key files.

```bash
gcloud artifacts repositories create ai-lab --repository-format=docker --location="$GCP_REGION" --project="$GCP_PROJECT"
IMAGE="$GCP_REGION-docker.pkg.dev/$GCP_PROJECT/ai-lab/inference:pilot"
gcloud builds submit infra/containers/inference --tag "$IMAGE" --project "$GCP_PROJECT"
sed "s|INFERENCE_IMAGE|$IMAGE|" infra/compute/gcp/gke/jobs/inference.yaml | kubectl create -f -
kubectl wait --for=condition=complete job/inference-smoke-test --timeout=30m
: "${LAB_DATA_ROOT:?Set external LAB_DATA_ROOT first}"
mkdir -p "$LAB_DATA_ROOT/results/inference-benchmarks"
kubectl logs job/inference-smoke-test > "$LAB_DATA_ROOT/results/inference-benchmarks/gke-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
```

Run the second block from repository root with the environment still loaded. Collect logs before TTL cleanup. For repeat runs delete the completed Job first. If a job fails, inspect kubectl describe job and pods, then delete it. GPU provisioning may fail because of quota or regional capacity. Model download needs outbound access. The model revision defaults to main for this smoke test; pin a commit for reproducible benchmarks. JSONL is separate from existing routing CSVs; dashboard integration is deferred. Metrics include model loading and generation throughput, not TTFT or provisioning latency.

## Cleanup

Verify the current kubectl context before deleting jobs. Delete only the dedicated pilot cluster when finished. Cluster deletion does not delete Artifact Registry images or other project resources.

```bash
kubectl delete job gpu-smoke-test inference-smoke-test --ignore-not-found
gcloud container clusters delete "$GKE_CLUSTER" --region "$GCP_REGION" --project "$GCP_PROJECT"
```

If the dedicated image repository is no longer needed, delete it separately in the console. Check billing after cleanup. Job deadlines limit runtime, not total cloud charges. No deployment has been validated yet.
