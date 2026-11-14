# Running through ACTIVATE

`workflow.yaml` runs the pipeline on a GPU resource as one workflow run with one step per stage. Each step's output and duration appear in the run record, and the stage records stay in the pipeline directory on the resource.

## Steps

| Step | What it does |
|---|---|
| Clone or update the pipeline repository | Clones `repository` at `repository_branch` into `pipeline_dir`, or fast-forwards an existing clone, and prints the commit. |
| Check the GPU and the stage environments | Prints GPU memory, runs `setup_envs.sh` (a no-op when the environments exist), and prints the Heretic, Unsloth, model-signing and OpenSSL versions. |
| Intake through Report | One step per stage, each calling `run_pipeline.sh <config> <gpu_ids> <start_stage> <stage>`. A stage before `start_stage` prints that it was skipped. |

A failed step fails the run and the later steps do not start. The gate step retries with smaller edits up to `gate.max_attempts` exports. When the last one is still `NO-GO` the step fails, unless the config sets `gate.fallback_to_stock` and the stock model already meets the domain refusal limit. With `gate.skip_edit_when_stock_within_limit` and a stock model within that limit, the abliterate and gate steps finish in seconds and record that no edit was required. The release step fails when the fine-tuned weights miss a limit in the config's `release` block or a signature check fails, and the weights are then left unsigned. The monitoring step fails when a signature, a hash or the regression rerun does not match the release.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `resource` | none | Cluster to run on, as a `pw://<user>/<cluster>` URI. Steps run on its login or head node over SSH. |
| `repository` | this repository's SSH URL | Repository to clone. |
| `repository_branch` | `main` | Branch to clone or update. |
| `pipeline_dir` | `~/activate-model-pipeline` | Directory on the resource for the clone, environments, weights, data and records. |
| `config` | `configs/granite-4.2-3b.json` | Model config, relative to the pipeline directory. |
| `gpu_ids` | `0` | `CUDA_VISIBLE_DEVICES` for every stage. |
| `start_stage` | `intake` | First stage to run. Earlier stages are skipped and their outputs reused. |

## Launching

Copy `inputs.example.json` to a site file, set `resource`, and run the workflow from a checkout of this repository. Site input files (`inputs.*.json`) are ignored by git.

```
cp inputs.example.json inputs.mysite.json
pw --context <context> workflows run -i inputs.mysite.json ./workflow.yaml
pw --context <context> workflows runs list
pw --context <context> workflows runs logs <run>
```

The workflow runs the stage code from the branch on GitHub, so push changes before launching. The local `workflow.yaml` is the one submitted.

## What the resource needs

The resource needs an NVIDIA GPU with drivers, `git` with read access to the repository (an SSH key registered with GitHub for the default SSH URL), `openssl`, and `uv` on the `PATH` or in `~/.local/bin`. The release stage's verification with no network uses `unshare -rn`; on a host that does not allow an unprivileged network namespace that verification is recorded as not run. The first run builds three Python environments from the lock files, about 11 GB in total. Intake needs outbound access to the Hugging Face Hub and to Sigstore for signature verification, and the abliterate stage downloads Heretic's two prompt datasets from the Hub on first use.

Sizing for the first model, measured at 4-bit on a 24 GB card with about 6 GB free: evaluation peaks near 5 GB of GPU memory, the Heretic search near 3 GB, and the fine-tune at 3.4 GB with batch size 4. The 300-step fine-tune takes about nine minutes, each evaluation about two, the 40-trial Heretic search about forty, and the release stage under a minute without the GPU. Disk use per model is about three times the weight size (stock, abliterated and merged fine-tuned copies) plus the adapter.

## Restarting part of a run

Set `start_stage` to rerun from a stage with the outputs of earlier stages left in place. `gate` reuses existing abliterated weights and the list of trials already turned down, `finetune` reuses the gate result, `release` repeats the decision and signing on the existing fine-tuned weights and evaluations, `monitor` runs the check alone, and `report` rebuilds the summary from existing records. To change the refusal ceiling without repeating the search, edit `heretic.max_refusal_rate` and run `scripts/04_abliterate.py <config> export` on the resource, then start the workflow at `gate`.
